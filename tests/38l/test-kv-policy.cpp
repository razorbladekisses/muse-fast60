#include "ggml-cuda/muse-38l-kv-policy.h"

#include <cassert>
#include <cstdio>
#include <limits>

int main() {
    using namespace muse38l_kv;
    constexpr size_t row_pair = 288;
    constexpr int rows = budget_rows(1024*mib, row_pair, 1048576-65536);
    static_assert(rows >= 200000 && rows%page_rows == 0);
    static_assert(size_t(rows)*row_pair*layer_budget_shares <= 1024*mib);
    static_assert(budget_rows(1024*mib, row_pair, 257) == 256);
    static_assert(budget_rows(1, row_pair, 4096) == 0);

    coherence key({65536, 65536+rows});
    coherence value(key.allocation);
    const int end = 65536 + 4096;
    assert(key.changed(end).empty());
    assert(key.growth(end).begin == 65536 && key.growth(end).end == end);
    key.commit(end);
    assert(key.growth(end).empty());

    key.invalidate(65535, 513);
    key.invalidate(65536+1024, 256);
    assert(key.changed(end).begin == 65536 && key.changed(end).end == 65536+1280);
    assert(value.changed(end).empty());
    key.commit(65536+768);
    assert(key.changed(end).begin == 65536+768);
    assert(key.changed(65536+512).empty());
    key.commit(end);
    assert(key.changed(end).empty());

    key.invalidate(end-10, std::numeric_limits<int>::max());
    assert(key.changed(end).begin == end-10 && key.changed(end).end == end);
    key.invalidate(0, -1);
    assert(key.changed(end).empty());
    assert(key.growth(end).begin == 65536 && key.growth(end).end == end);
    std::puts("Muse 38l historical KV budget and coherence passed");
}

