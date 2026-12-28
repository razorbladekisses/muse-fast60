#include "muse-38i-mask.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
constexpr int page_rows = 256;
constexpr int queries = 256;

void check_selected_pages(int prefix) {
    const int n_kv = std::min(muse38i::max_context, (prefix + queries + page_rows-1)/page_rows*page_rows);
    std::vector<int> selected{0, 1, 15, n_kv/page_rows/2};
    for (int page = prefix/page_rows-1; page < n_kv/page_rows; ++page) {
        selected.push_back(page);
    }

    // Compare the kernel's compact gather with a dense causal reference.
    for (int qi = 0; qi < queries; ++qi) {
        const int limit = prefix + qi;
        std::vector<uint16_t> reference(n_kv, 0xfc00u);
        std::fill_n(reference.begin(), limit+1, uint16_t(0));
        for (int page : selected) {
            for (int lane = 0; lane < page_rows; ++lane) {
                const int idx = page*page_rows + lane;
                assert(muse38i::causal_mask_bits(idx, limit) == reference[idx]);
            }
        }
    }
}

void check_dense_slices(int prefix) {
    // Every slice needs only 8 rows of the dense mask. Check both the last
    // visible key and the first padded key for all 256 queries.
    const int n_kv = std::min(muse38i::max_context, (prefix + queries + page_rows-1)/page_rows*page_rows);
    for (int at = 0; at < queries; at += muse38i::fallback_queries) {
        for (int q = 0; q < muse38i::fallback_queries; ++q) {
            const int limit = prefix + at + q;
            assert(muse38i::causal_mask_bits(0, limit) == 0);
            assert(muse38i::causal_mask_bits(limit, limit) == 0);
            if (limit+1 < n_kv) assert(muse38i::causal_mask_bits(limit+1, limit) == 0xfc00u);
        }
    }
    const size_t bytes = size_t(n_kv)*muse38i::fallback_queries*sizeof(uint16_t);
    assert(bytes <= 16u*1024*1024);
}
} // namespace

int main() {
    static_assert(muse38i::compact_mask_flag == 8);
    for (int prefix : std::array<int, 6>{253952, 262145, 516096, 520191, 1040384, 1048320}) {
        check_selected_pages(prefix);
        check_dense_slices(prefix);
    }
}
