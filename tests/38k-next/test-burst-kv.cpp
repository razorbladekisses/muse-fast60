// Test physical and logical KV state without allocating tensor buffers.
#include "muse-38kn-burst-kv.h"
#include <cassert>
#include <iostream>
#include <memory>
#include <vector>

namespace kv = muse38kn_burst_kv;
static constexpr int first = 32000;
static uint32_t a(int i) { return (7*i + 83) % 128; }
static uint32_t b(int i) { return (9*i + 109) % 128; }

static void put(llama_kv_cells & cells, uint32_t slot, int pos, int token) {
    cells.pos_set(slot, pos);
    cells.seq_add(slot, 0);
    llama_kv_cell_ext ext{};
    ext.x = pos;
    ext.y = slot;
    ext.tok = token;
    cells.ext_set(slot, ext);
}

static void exercise(int width, int evaluated, int keep) {
    auto base = std::make_unique<llama_kv_cells>();
    auto swa = std::make_unique<llama_kv_cells>();
    base->resize(128);
    swa->resize(128);
    std::vector<llama_token> before(width), after(width);
    std::vector<std::pair<uint32_t, uint32_t>> expected, seen;
    for (int i = 0; i < width; ++i) {
        before[i] = 512 + i;
        after[i] = i < 8 || i % 3 == 0 ? before[i] : 8192 + i;
        if (i < evaluated && before[i] != after[i]) expected.emplace_back(a(i), b(i));
        put(*base, a(i), first + i, before[i]);
        put(*swa, b(i), first + i, before[i]);
    }
    put(*swa, b(-1), first - 1, 101);
    put(*base, a(-1), first - 1, 101);
    auto dirty = [&](uint32_t u, uint32_t v) { seen.emplace_back(u, v); };
    auto run = [&] { return kv::relabel(*base, *swa, first, evaluated, before.data(), after.data(), dirty); };
    auto inspect = [&](int valid, bool published) {
        for (int i = 0; i < valid; ++i) {
            auto x = base->ext_get(a(i)), y = swa->ext_get(b(i));
            const auto want = (published && i < evaluated) ? after[i] : before[i];
            assert(x.tok == want && y.tok == want);
            assert(base->seq_pos_tok_le(0, first+i) == want);
            assert(swa->seq_pos_tok_le(0, first+i) == want);
            assert(x.x == first+i && y.x == first+i && x.y == (int)a(i) && y.y == (int)b(i));
        }
        assert(swa->seq_pos_tok_le(0, first-1) == 101 && base->seq_pos_tok_le(0, first-1) == 101);
        if (!published) assert(seen.empty());
    };

    assert(!kv::relabel(*base, *base, first, evaluated, before.data(), after.data(), dirty));
    for (int n : {0, 8, evaluated-1, 65, 72}) {
        assert(!kv::relabel(*base, *swa, first, n, before.data(), after.data(), dirty));
    }
    assert(!kv::relabel(*base, *swa, first+1, evaluated, before.data(), after.data(), dirty));
    assert(!kv::relabel(*base, *swa, 32769-evaluated, evaluated, before.data(), after.data(), dirty));
    ++after[7];
    assert(!run());
    --after[7];
    const int last = evaluated - 1;
    const auto bad = b(last);
    const auto saved = after[last];
    after[last] = muse38kn_rounds::vocabulary;
    assert(!run());
    after[last] = saved;
    swa->seq_add(bad, 1);
    assert(!run());
    assert(!swa->seq_rm(bad, 1));
    inspect(width, false);
    auto ext = swa->ext_get(bad);
    auto wrong = ext;
    wrong.tok = 293;
    swa->ext_set(bad, wrong);
    assert(!run());
    swa->ext_set(bad, ext);
    inspect(width, false);

    put(*swa, b(width), first+last, before[last]);
    assert(!run());
    swa->rm(b(width));
    inspect(width, false);
    swa->rm(bad);
    assert(!run());
    put(*swa, bad, first+last+1, before[last]);
    assert(!swa->pos_add(bad, -1));
    assert(!run());
    swa->rm(bad);
    put(*swa, bad, first+last, before[last]);
    inspect(width, false);

    assert(run());
    assert(seen == expected);
    inspect(width, true);
    // A second submission of the same receipt must fail without changing a row.
    assert(!run() && seen == expected);
    // A partial rejection on the last stage removes both evaluated and skipped positions.
    base->seq_rm(0, first+keep, first+width);
    swa->seq_rm(0, first+keep, first+width);
    inspect(keep, true);
    for (int i = keep; i < width; ++i) {
        assert(base->is_empty(a(i)) && swa->is_empty(b(i)));
    }
    assert(swa->seq_n_cells(0) == keep+1 && base->seq_n_cells(0) == keep+1);
}

int main() {
    int full{}, sliding{};
    using guard = kv::reservation;
    assert(guard::limit(&sliding, 0, first+32) == first+32);
    {
        guard outer(&sliding, first);
        assert(guard::limit(&sliding, 0, first+32) == first);
        assert(guard::limit(&sliding, 0, first-2) == first-2);
        assert(guard::limit(&sliding, 1, first+32) == first+32);
        assert(guard::limit(&full, 0, first+32) == first+32);
        {
            guard nested(&full, first-1);
            assert(guard::limit(&full, 0, first+32) == first-1);
            assert(guard::limit(&sliding, 0, first+32) == first+32);
        }
        assert(guard::limit(&sliding, 0, first+32) == first);
    }
    assert(guard::limit(&sliding, 0, first+32) == first+32);
    for (int width : {16, 32, 64}) {
        for (int n = 16; n <= width; n += 8) {
            exercise(width, n, n);
            exercise(width, n, n-5);
            exercise(width, n, 8);
        }
    }
    std::cout << "KV token metadata, wrapped banks, rollback and SWA reservation OK\n";
}
